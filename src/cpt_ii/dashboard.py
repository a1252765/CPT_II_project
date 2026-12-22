"""Dashboard de resultados y visualizaciones interactivas para CPT-II."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from cpt_ii.classifier import ClassificationResult, predict_adhd_profile
from cpt_ii.report import (
    build_classification_guide,
    build_html_report,
    build_reading_interpretations,
    build_variables_glossary,
    detect_share_base_url,
    generate_qr_png,
)
from cpt_ii.scoring import (
    PERSEVERATION_THRESHOLD_MS,
    CPTMetrics,
    TrialResult,
    export_arc_compatible_csv,
    trials_to_dataframe,
)


def _render_classification_section(classification: ClassificationResult) -> None:
    """Renderiza la evaluación generada por el modelo de MLS_project."""
    st.markdown("### Evaluación mediante Modelo de Clasificación (`MLS_project`)")

    col_pred, col_prob, col_risk = st.columns(3)
    col_pred.metric("Clasificación", classification.predicted_label)
    col_prob.metric(
        "Probabilidad Perfil TDAH",
        f"{classification.probability_adhd * 100:.1f}%",
        f"Control: {classification.probability_control * 100:.1f}%",
        delta_color="off",
    )
    col_risk.metric("Nivel Orientativo", classification.risk_level)

    st.progress(
        min(max(classification.probability_adhd, 0.0), 1.0),
        text=(
            f"Score del modelo ({classification.model_name}): "
            f"{classification.probability_adhd:.3f}"
        ),
    )

    feat_rows = [
        {
            "Biomarcador": name,
            "Valor en esta sesión": round(val, 4),
            "Importancia RF": round(
                classification.feature_importances.get(name, 0.0), 4
            ),
        }
        for name, val in classification.features.items()
    ]
    feat_df = pd.DataFrame(feat_rows).sort_values("Importancia RF", ascending=True)

    c_tbl, c_imp = st.columns([1, 1.2])
    with c_tbl:
        st.dataframe(
            feat_df.sort_values("Importancia RF", ascending=False),
            use_container_width=True,
            hide_index=True,
        )
    with c_imp:
        fig_imp = px.bar(
            feat_df,
            x="Importancia RF",
            y="Biomarcador",
            orientation="h",
            template="plotly_dark",
            color="Importancia RF",
            color_continuous_scale="Blues",
        )
        fig_imp.update_layout(
            height=300,
            margin=dict(l=10, r=10, t=10, b=10),
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    st.info(
        "**Referencia del modelo (`MLS_project`):** `RandomForestClassifier` "
        "(entrenado con validación cruzada `5x5` sobre `n = 97` pacientes adultos "
        "de HYPERAKTIV; `OOF ROC-AUC = 0.789`, `Accuracy = 73.2%`). "
        "Esta salida es **experimental y orientativa**; no sustituye una "
        "evaluación clínica ni constituye un diagnóstico médico."
    )

    with st.expander(
        "¿Qué significa cada clasificación, probabilidad y nivel orientativo?",
        expanded=True,
    ):
        for item in build_classification_guide():
            st.markdown(f"- **{item['concept']}:** {item['meaning']}")


def render_dashboard(
    trials: list[TrialResult],
    metrics: CPTMetrics,
    sex: int = 0,
    age_group: int = 1,
    session_key: str | None = None,
) -> None:
    """Renderiza el dashboard completo de métricas, evaluación ML, QR y descargas."""
    df = trials_to_dataframe(trials)
    export_figures: list[tuple[str, go.Figure]] = []
    classification: ClassificationResult | None = None

    st.subheader(f"Dashboard de Resultados · Participante `{metrics.participant_id}`")
    if metrics.is_valid_session:
        st.success(
            f"Sesión válida (`Assessment Status = {metrics.assessment_status}`) · "
            f"{metrics.total_trials} ensayos · Duración: "
            f"{metrics.assessment_duration_ms / 1000:.1f} s"
        )
    else:
        st.error(
            f"Sesión inválida (`Assessment Status = {metrics.assessment_status}`): "
            f"omisiones ({metrics.percent_omissions:.1f}%) superan el umbral clínico "
            "equivalente a `Raw Score Omissions >= 300`."
        )

    # Fila 1 de KPIs principales
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hit RT (Media)", f"{metrics.raw_hit_rt:.1f} ms")
    c2.metric("Hit SE (Error Est.)", f"{metrics.raw_hit_se:.2f} ms")
    c3.metric(
        "Omisiones (Inatención)",
        f"{metrics.raw_omissions} / {metrics.n_go_trials}",
        f"{metrics.percent_omissions:.1f}%",
        delta_color="inverse",
    )
    c4.metric(
        "Comisiones (Impulsividad)",
        f"{metrics.raw_commissions} / {metrics.n_nogo_trials}",
        f"{metrics.percent_commissions:.1f}%",
        delta_color="inverse",
    )

    # Fila 2 de KPIs de detección de señales y consistencia
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Detectabilidad (d')", f"{metrics.raw_dprime:.3f}")
    c6.metric("Estilo de Respuesta (β)", f"{metrics.raw_beta:.3f}")
    c7.metric("Variabilidad SE (VarSE)", f"{metrics.raw_var_se:.2f} ms")
    c8.metric(
        "Perseveraciones (<100 ms)",
        f"{metrics.raw_perseverations}",
        f"{metrics.percent_perseverations:.1f}%",
        delta_color="inverse",
    )

    st.divider()
    try:
        classification = predict_adhd_profile(trials, sex=sex, age_group=age_group)
        _render_classification_section(classification)
        st.divider()
    except FileNotFoundError as exc:
        st.warning(str(exc))

    # Gráficas de Bloque e ISI
    col_left, col_right = st.columns(2)

    valid_hits = df[df["outcome"] == "Hit"].copy()

    with col_left:
        st.markdown("#### Desempeño por Bloque (Vigilancia)")
        if not valid_hits.empty:
            blk_stats = (
                valid_hits.groupby("block")["rt_ms"]
                .agg(["mean", "std", "count"])
                .reset_index()
            )
            blk_stats["se"] = blk_stats["std"].fillna(0.0) / blk_stats["count"].pow(0.5)
            fig_blk = go.Figure()
            fig_blk.add_trace(
                go.Scatter(
                    x=blk_stats["block"],
                    y=blk_stats["mean"],
                    error_y=dict(type="data", array=blk_stats["se"], visible=True),
                    mode="lines+markers",
                    name="Hit RT",
                    line=dict(color="#38bdf8", width=3),
                    marker=dict(size=8),
                )
            )
            fig_blk.update_layout(
                xaxis_title="Bloque",
                yaxis_title="Hit RT medio (ms)",
                template="plotly_dark",
                height=340,
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig_blk, use_container_width=True)
            export_figures.append(("Desempeño por Bloque (Vigilancia)", fig_blk))
        else:
            st.info("No hay hits válidos suficientes para graficar por bloque.")
        st.caption(
            f"Pendiente `HitRTBlock`: **{metrics.raw_hit_rt_block:+.2f} ms/bloque** · "
            f"`HitSEBlock`: **{metrics.raw_hit_se_block:+.2f}**"
        )

    with col_right:
        st.markdown("#### Desempeño por ISI (1s · 2s · 4s)")
        if not valid_hits.empty:
            isi_stats = (
                valid_hits.groupby("isi_ms")["rt_ms"]
                .agg(["mean", "std", "count"])
                .reset_index()
            )
            isi_stats["se"] = isi_stats["std"].fillna(0.0) / isi_stats["count"].pow(0.5)
            isi_stats["isi_label"] = isi_stats["isi_ms"].map(
                lambda v: f"{v / 1000:.0f} s"
            )
            fig_isi = go.Figure()
            fig_isi.add_trace(
                go.Scatter(
                    x=isi_stats["isi_label"],
                    y=isi_stats["mean"],
                    error_y=dict(type="data", array=isi_stats["se"], visible=True),
                    mode="lines+markers",
                    name="Hit RT",
                    line=dict(color="#818cf8", width=3),
                    marker=dict(size=8),
                )
            )
            fig_isi.update_layout(
                xaxis_title="Intervalo Interestímulo (ISI)",
                yaxis_title="Hit RT medio (ms)",
                template="plotly_dark",
                height=340,
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig_isi, use_container_width=True)
            export_figures.append(("Desempeño por ISI (1s · 2s · 4s)", fig_isi))
        else:
            st.info("No hay hits válidos suficientes para graficar por ISI.")
        st.caption(
            f"Pendiente `HitRTIsi`: **{metrics.raw_hit_rt_isi:+.2f} ms/nivel** · "
            f"`HitSEIsi`: **{metrics.raw_hit_se_isi:+.2f}**"
        )

    # Segunda fila de gráficas: Distribución RT y desglose de resultados
    col_dist, col_out = st.columns(2)

    with col_dist:
        st.markdown("#### Distribución de Tiempos de Reacción")
        rt_df = df[df["rt_ms"].notna()]
        if not rt_df.empty:
            fig_hist = px.histogram(
                rt_df,
                x="rt_ms",
                color="outcome",
                nbins=25,
                template="plotly_dark",
                color_discrete_map={
                    "Hit": "#38bdf8",
                    "Commission": "#f87171",
                    "Perseveration": "#fbbf24",
                },
            )
            fig_hist.add_vline(
                x=PERSEVERATION_THRESHOLD_MS,
                line_dash="dash",
                line_color="#fbbf24",
                annotation_text="100 ms",
            )
            fig_hist.update_layout(
                xaxis_title="Tiempo de reacción (ms)",
                yaxis_title="Frecuencia",
                height=340,
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig_hist, use_container_width=True)
            export_figures.append(("Distribución de Tiempos de Reacción", fig_hist))
        else:
            st.info("No se registraron respuestas.")

    with col_out:
        st.markdown("#### Serie Temporal Ensayo por Ensayo")
        if not rt_df.empty:
            fig_ts = px.scatter(
                rt_df,
                x="trial_index",
                y="rt_ms",
                color="outcome",
                symbol="isi_ms",
                template="plotly_dark",
                color_discrete_map={
                    "Hit": "#38bdf8",
                    "Commission": "#f87171",
                    "Perseveration": "#fbbf24",
                },
            )
            fig_ts.update_layout(
                xaxis_title="Número de ensayo",
                yaxis_title="RT (ms)",
                height=340,
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig_ts, use_container_width=True)
            export_figures.append(("Serie Temporal Ensayo por Ensayo", fig_ts))
        else:
            st.info("No hay tiempos de reacción para graficar.")

    # Interpretación personalizada de lecturas y gráficas
    with st.expander(
        "Interpretación de tus Lecturas y Gráficas (no diagnóstica)",
        expanded=True,
    ):
        for item in build_reading_interpretations(metrics, classification):
            st.markdown(f"**{item['title']}** — `{item['reading']}`")
            st.write(item["meaning"])
        st.caption(
            "Nota metodológica: esta implementación calcula puntajes crudos "
            "compatibles con el esquema HYPERAKTIV (`ARC_project`). Los puntajes T "
            "normativos comerciales de Conners' CPT-II requieren baremos propietarios."
        )

    glossary_df = pd.DataFrame(build_variables_glossary()).rename(
        columns={
            "variable": "Variable",
            "definition": "Cálculo / Rango",
            "meaning": "Qué mide",
        }
    )
    with st.expander(
        "Glosario de Variables y Biomarcadores (ej. hit_rt_cv, fatigue_rt_diff, d')",
        expanded=False,
    ):
        st.dataframe(glossary_df, use_container_width=True, hide_index=True)

    # Compartir por QR y exportar resultados
    st.divider()
    st.markdown("#### Llevarse resultados y gráficas (QR y Exportación)")
    qr_col, dl_col = st.columns([1, 1.5])

    with qr_col:
        if session_key:
            default_base = detect_share_base_url(st.context.headers.get("Host"))
            base_url = st.text_input(
                "URL base para el QR (misma red Wi-Fi)",
                value=default_base,
                key="qr_base_url",
            )
            share_url = f"{base_url.rstrip('/')}/?session={session_key}"
            qr_bytes = generate_qr_png(share_url)
            st.image(
                qr_bytes,
                caption=(
                    "Escanea con tu celular para abrir tus resultados, "
                    "gráficas e interpretación personalizada"
                ),
                width=220,
            )
            st.caption(f"Enlace directo: `{share_url}`")
            if "localhost" in base_url or "127.0.0.1" in base_url:
                st.caption(
                    "Si corres en Docker y quieres escanear desde tu celular en la "
                    "misma red Wi-Fi, sustituye `localhost` por la IP local de tu PC "
                    "(ej. `http://192.168.1.X:8501`)."
                )
        else:
            st.info(
                "Las sesiones simuladas no se almacenan en base de datos ni en disco, "
                "por lo que no generan enlace QR persistente."
            )

    with dl_col:
        html_bytes = build_html_report(
            metrics=metrics,
            classification=classification,
            figures=export_figures,
        )
        arc_csv_bytes = export_arc_compatible_csv(trials, metrics)
        trial_csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
        glossary_csv_bytes = glossary_df.to_csv(index=False).encode("utf-8-sig")

        st.download_button(
            label="Descargar Reporte Completo con Gráficas (HTML)",
            data=html_bytes,
            file_name=f"CPT_II_reporte_{metrics.participant_id}.html",
            mime="text/html",
            type="primary",
            use_container_width=True,
        )
        st.download_button(
            label="Descargar CSV compatible con ARC_project (;)",
            data=arc_csv_bytes,
            file_name=f"CPT_II_session_{metrics.participant_id}.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.download_button(
            label="Descargar detalle ensayo por ensayo (CSV)",
            data=trial_csv_bytes,
            file_name=f"CPT_II_trials_{metrics.participant_id}.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.download_button(
            label="Descargar Diccionario de Variables (CSV)",
            data=glossary_csv_bytes,
            file_name="CPT_II_diccionario_variables.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with st.expander("Tabla de ensayos registrados"):
        st.dataframe(df, use_container_width=True, height=280)
