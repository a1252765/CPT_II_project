"""Página privada de estadísticas globales y gestión de base de datos."""

from __future__ import annotations

import hmac
import os
from pathlib import Path

import plotly.express as px
import streamlit as st

from cpt_ii.classifier import AGE_GROUP_LABELS, SEX_LABELS
from cpt_ii.storage import SessionRepository, sessions_to_summary_dataframe

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SESSIONS_DIR = PROJECT_ROOT / "data" / "sessions"


def _load_admin_password() -> str:
    """Lee CPT_ADMIN_PASSWORD desde el entorno o desde un archivo .env local."""
    env_pw = os.getenv("CPT_ADMIN_PASSWORD", "").strip()
    if env_pw:
        return env_pw
    dotenv_path = PROJECT_ROOT / ".env"
    if dotenv_path.exists():
        for line in dotenv_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, val = stripped.split("=", 1)
            if key.strip() == "CPT_ADMIN_PASSWORD":
                return val.strip().strip('"').strip("'")
    return ""


def _require_admin_auth() -> bool:
    """Solicita contraseña de administrador para acceder a los datos globales."""
    expected_pw = _load_admin_password()
    if not expected_pw:
        st.error(
            "Acceso bloqueado: configura `CPT_ADMIN_PASSWORD` como variable de "
            "entorno o dentro del archivo `.env` en la raíz del proyecto para "
            "habilitar esta sección privada."
        )
        st.code("export CPT_ADMIN_PASSWORD='tu-clave-segura'", language="bash")
        return False

    if st.session_state.get("admin_authenticated", False):
        return True

    st.subheader("Acceso Privado · Estadísticas y Base de Datos")
    st.info(
        "Esta sección contiene registros almacenados de los participantes y está "
        "restringida únicamente al administrador."
    )
    with st.form("admin_login_form"):
        entered_pw = st.text_input(
            "Contraseña de administrador",
            type="password",
            placeholder="Ingresa CPT_ADMIN_PASSWORD",
        )
        submitted = st.form_submit_button("Desbloquear sección", type="primary")
        if submitted:
            if hmac.compare_digest(entered_pw, expected_pw):
                st.session_state["admin_authenticated"] = True
                st.rerun()
            else:
                st.error("Contraseña incorrecta.")
    return False


def main() -> None:
    st.set_page_config(
        page_title="Estadísticas Globales · CPT-II",
        page_icon="📊",
        layout="wide",
    )

    st.title("📊 Estadísticas Globales de Sesiones CPT-II")
    st.caption(
        "Sección privada · Análisis agregado y administración de la base de datos."
    )

    if not _require_admin_auth():
        return

    repo = SessionRepository(sessions_dir=SESSIONS_DIR)
    sessions, source = repo.list_sessions()

    with st.sidebar:
        if source == "mongodb":
            st.success("Fuente de datos: MongoDB")
        else:
            st.info("Fuente de datos: Respaldo local (`data/sessions`)")
        if st.button("Actualizar datos", use_container_width=True):
            st.rerun()
        if st.button("Cerrar sesión de administrador", use_container_width=True):
            st.session_state["admin_authenticated"] = False
            st.rerun()

    df = sessions_to_summary_dataframe(sessions)
    if df.empty:
        st.info(
            "Aún no hay sesiones reales almacenadas en la base de datos. "
            "Completa una prueba en la página principal para ver las estadísticas."
        )
        return

    df["sex_label"] = df["sex"].map(lambda v: SEX_LABELS.get(v, str(v)))
    df["age_label"] = df["age_group"].map(lambda v: AGE_GROUP_LABELS.get(v, str(v)))
    df["class_label"] = df["predicted_label"].fillna("Sin clasificar")

    with st.sidebar:
        st.header("Filtros")
        only_valid = st.checkbox("Solo sesiones válidas", value=True)
        if only_valid and "is_valid_session" in df.columns:
            df = df[df["is_valid_session"].fillna(False)]

    if df.empty:
        st.warning("No hay sesiones que coincidan con el filtro seleccionado.")
        return

    # KPIs globales
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Sesiones registradas", f"{len(df)}")
    valid_pct = df["is_valid_session"].mean() * 100.0
    c2.metric("Sesiones válidas", f"{valid_pct:.1f}%")
    c3.metric("Hit RT promedio", f"{df['raw_hit_rt'].mean():.1f} ms")
    c4.metric("% Omisiones promedio", f"{df['percent_omissions'].mean():.1f}%")
    c5.metric("% Comisiones promedio", f"{df['percent_commissions'].mean():.1f}%")

    if df["probability_adhd"].notna().any():
        adhd_pct = (df["predicted_class"] == 1).mean() * 100.0
        st.metric(
            "Proporción Perfil compatible con TDAH (MLS_project)",
            f"{adhd_pct:.1f}%",
            f"Probabilidad media: {df['probability_adhd'].mean() * 100:.1f}%",
            delta_color="off",
        )

    st.divider()

    # Fila 1 de gráficas
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Distribución de Probabilidad de Perfil TDAH")
        prob_df = df[df["probability_adhd"].notna()]
        if not prob_df.empty:
            fig_prob = px.histogram(
                prob_df,
                x="probability_adhd",
                color="risk_level",
                nbins=15,
                template="plotly_dark",
                color_discrete_map={
                    "Bajo": "#34d399",
                    "Moderado / Limítrofe": "#fbbf24",
                    "Elevado": "#f87171",
                },
            )
            fig_prob.update_layout(
                xaxis_title="Probabilidad estimada (0–1)",
                yaxis_title="Cantidad de sesiones",
                height=340,
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig_prob, use_container_width=True)
        else:
            st.info("No hay evaluaciones del modelo disponibles.")

    with col_b:
        st.markdown("#### Inatención vs. Impulsividad (% Omisiones vs. % Comisiones)")
        fig_scat = px.scatter(
            df,
            x="percent_omissions",
            y="percent_commissions",
            color="class_label",
            size="raw_hit_se",
            hover_data=["participant_id", "raw_hit_rt", "raw_dprime"],
            template="plotly_dark",
        )
        fig_scat.update_layout(
            xaxis_title="% Omisiones (Inatención)",
            yaxis_title="% Comisiones (Impulsividad)",
            height=340,
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(fig_scat, use_container_width=True)

    # Fila 2 de gráficas
    col_c, col_d = st.columns(2)
    with col_c:
        st.markdown("#### Hit RT por Clasificación / Grupo")
        fig_box = px.box(
            df,
            x="class_label",
            y="raw_hit_rt",
            color="class_label",
            points="all",
            template="plotly_dark",
        )
        fig_box.update_layout(
            xaxis_title="Clasificación del modelo",
            yaxis_title="Hit RT medio (ms)",
            showlegend=False,
            height=340,
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with col_d:
        st.markdown("#### Distribución por Grupo Etario y Sexo")
        fig_demo = px.histogram(
            df,
            x="age_label",
            color="sex_label",
            barmode="group",
            template="plotly_dark",
        )
        fig_demo.update_layout(
            xaxis_title="Grupo etario",
            yaxis_title="Sesiones",
            height=340,
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(fig_demo, use_container_width=True)

    st.divider()
    st.markdown("#### Resumen Estadístico Descriptivo")
    num_cols = [
        "raw_hit_rt",
        "raw_hit_se",
        "raw_var_se",
        "percent_omissions",
        "percent_commissions",
        "raw_dprime",
        "raw_beta",
        "probability_adhd",
    ]
    available_cols = [c for c in num_cols if c in df.columns and df[c].notna().any()]
    if available_cols:
        st.dataframe(df[available_cols].describe().round(3), use_container_width=True)

    st.markdown("#### Gestión de Sesiones Almacenadas")
    display_cols = [
        "session_key",
        "participant_id",
        "contact_info",
        "created_at",
        "mode",
        "sex_label",
        "age_years",
        "age_label",
        "diagnosed_adhd",
        "on_medication",
        "total_trials",
        "is_valid_session",
        "raw_hit_rt",
        "percent_omissions",
        "percent_commissions",
        "class_label",
        "probability_adhd",
        "risk_level",
    ]
    table_df = df[[c for c in display_cols if c in df.columns]].copy()
    table_df.insert(0, "Eliminar", False)

    edited_df = st.data_editor(
        table_df,
        use_container_width=True,
        hide_index=True,
        disabled=[c for c in table_df.columns if c != "Eliminar"],
        column_config={
            "Eliminar": st.column_config.CheckboxColumn(
                "Eliminar",
                help="Marca los registros que deseas eliminar de la base de datos.",
                default=False,
            ),
            "sex_label": st.column_config.TextColumn("Sexo"),
            "age_years": st.column_config.NumberColumn("Edad (años)", format="%d"),
            "age_label": st.column_config.TextColumn("Grupo etario"),
            "diagnosed_adhd": st.column_config.TextColumn("Diagnóstico TDAH"),
            "on_medication": st.column_config.TextColumn("Bajo medicación"),
            "contact_info": st.column_config.TextColumn("Nombre / Correo (opcional)"),
        },
        key="sessions_admin_table",
    )

    selected_keys = edited_df.loc[edited_df["Eliminar"], "session_key"].tolist()
    btn_col1, btn_col2, btn_col3 = st.columns([1.2, 1.2, 1.6])

    with btn_col1:
        if st.button(
            f"Eliminar seleccionados ({len(selected_keys)})",
            type="primary",
            disabled=len(selected_keys) == 0,
            use_container_width=True,
        ):
            removed = repo.delete_sessions(selected_keys)
            st.toast(f"Se eliminaron {removed} registro(s).")
            st.rerun()

    with btn_col2:
        confirm_all = st.checkbox(
            "Confirmar borrado total",
            key="confirm_delete_all",
        )
        if st.button(
            "Eliminar todos los registros",
            disabled=not confirm_all,
            use_container_width=True,
        ):
            all_keys = df["session_key"].dropna().tolist()
            removed = repo.delete_sessions(all_keys)
            st.toast(f"Se eliminaron {removed} registro(s).")
            st.rerun()

    with btn_col3:
        st.download_button(
            label="Descargar resumen consolidado (CSV)",
            data=df.to_csv(index=False).encode("utf-8-sig"),
            file_name="CPT_II_estadisticas_globales.csv",
            mime="text/csv",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
