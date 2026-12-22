"""Generación de código QR, snapshots de sesión y reporte HTML autocontenido."""

from __future__ import annotations

import io
import ipaddress
import json
import os
import socket
from dataclasses import asdict
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import qrcode

from cpt_ii.classifier import ClassificationResult
from cpt_ii.scoring import CPTMetrics, TrialResult

_DOCKER_BRIDGE_NET = ipaddress.ip_network("172.16.0.0/12")


def is_running_in_container() -> bool:
    """Detecta si la aplicación se está ejecutando dentro de Docker o Podman."""
    return (
        Path("/.dockerenv").exists()
        or Path("/run/.containerenv").exists()
        or bool(os.getenv("container"))
    )


def _is_container_bridge_ip(ip: str) -> bool:
    try:
        return ipaddress.ip_address(ip) in _DOCKER_BRIDGE_NET
    except ValueError:
        return False


def get_lan_ip() -> str:
    """Obtiene la IP local de red (LAN) para acceso desde dispositivos móviles."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return str(sock.getsockname()[0])
    except OSError:
        return "localhost"


def detect_share_base_url(host_header: str | None) -> str:
    """Construye la URL base compartible segura para host local y contenedores."""
    public_url = os.getenv("CPT_PUBLIC_URL", "").strip()
    if public_url:
        return public_url.rstrip("/")

    if not host_header:
        if is_running_in_container():
            return "http://localhost:8501"
        lan_ip = get_lan_ip()
        host_ip = "localhost" if _is_container_bridge_ip(lan_ip) else lan_ip
        return f"http://{host_ip}:8501"

    host = host_header.strip()
    if host.startswith(("http://", "https://")):
        return host.rstrip("/")

    if host.startswith("localhost") or host.startswith("127.0.0.1"):
        port = host.split(":", 1)[1] if ":" in host else "8501"
        if is_running_in_container():
            return f"http://localhost:{port}"
        lan_ip = get_lan_ip()
        if _is_container_bridge_ip(lan_ip):
            return f"http://localhost:{port}"
        return f"http://{lan_ip}:{port}"
    return f"http://{host}"


def generate_qr_png(data: str) -> bytes:
    """Genera una imagen PNG en memoria con el código QR para la URL dada."""
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=8,
        border=2,
    )
    qr.add_data(data)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#0f172a", back_color="#ffffff")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def save_session_snapshot(
    sessions_dir: Path,
    session_key: str,
    trials: list[TrialResult],
    participant_id: str,
    duration_ms: int,
    sex: int,
    age_group: int,
    age_years: int | None = None,
    diagnosed_adhd: str = "No especificado",
    on_medication: str = "N/A",
    contact_info: str = "",
) -> Path:
    """Guarda un snapshot JSON de la sesión para poder abrirla vía QR."""
    sessions_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "session_key": session_key,
        "participant_id": participant_id,
        "duration_ms": int(duration_ms),
        "sex": int(sex),
        "age_group": int(age_group),
        "age_years": int(age_years) if age_years is not None else None,
        "diagnosed_adhd": diagnosed_adhd,
        "on_medication": on_medication,
        "contact_info": contact_info.strip(),
        "trials": [asdict(t) for t in trials],
    }
    out_path = sessions_dir / f"{session_key}.json"
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    return out_path


def load_session_snapshot(
    sessions_dir: Path,
    session_key: str,
) -> dict[str, Any] | None:
    """Carga un snapshot JSON de sesión por su clave."""
    safe_key = "".join(c for c in session_key if c.isalnum() or c in ("-", "_"))
    if not safe_key:
        return None
    path = sessions_dir / f"{safe_key}.json"
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["trials"] = [TrialResult(**t) for t in raw["trials"]]
    return raw


def build_variables_glossary() -> list[dict[str, str]]:
    """Devuelve el glosario de variables del modelo MLS_project y métricas CPT-II."""
    return [
        {
            "variable": "hit_rt_cv",
            "definition": "hit_rt_std / (hit_rt_mean + 1e-6)",
            "meaning": (
                "Coeficiente de variación del tiempo de reacción. Mide la "
                "inestabilidad relativa de la atención (variabilidad intra-individual "
                "normalizada respecto a la velocidad media)."
            ),
        },
        {
            "variable": "hit_rt_mean",
            "definition": "Media de RT válidos (ms, ≥ 100 ms)",
            "meaning": (
                "Velocidad promedio de respuesta correcta ante estímulos objetivo (Go)."
            ),
        },
        {
            "variable": "hit_rt_std",
            "definition": "Desviación estándar de RT (ms)",
            "meaning": (
                "Dispersión absoluta de los tiempos de reacción válidos durante "
                "toda la sesión."
            ),
        },
        {
            "variable": "omission_rate",
            "definition": "Omisiones / Total estímulos Go (0–1)",
            "meaning": (
                "Proporción de letras objetivo sin respuesta. Refleja lapsos de "
                "inatención o desconexión momentánea."
            ),
        },
        {
            "variable": "commission_rate",
            "definition": "Comisiones / Total estímulos No-Go 'X' (0–1)",
            "meaning": (
                "Proporción de veces que se presionó ante la letra 'X'. Refleja "
                "impulsividad o fallo de control inhibitorio."
            ),
        },
        {
            "variable": "fatigue_rt_diff",
            "definition": "RT medio Bloque final − Bloque 1 (ms)",
            "meaning": (
                "Cambio de velocidad entre el inicio y el final de la prueba. "
                "Valores positivos altos indican fatiga o desgaste cognitivo."
            ),
        },
        {
            "variable": "SEX / AGE",
            "definition": "SEX (0=Fem, 1=Masc) · AGE (Grupo 1–4)",
            "meaning": (
                "Variables demográficas codificadas según el esquema HYPERAKTIV "
                "(AGE: 1=17–29, 2=30–39, 3=40–49, 4=50+ años)."
            ),
        },
        {
            "variable": "Hit SE / VarSE",
            "definition": "Error estándar de RT y su DE entre sub-bloques (ms)",
            "meaning": (
                "Consistencia de la velocidad de respuesta ensayo a ensayo (Hit SE) "
                "y estabilidad de esa consistencia a lo largo del tiempo (VarSE)."
            ),
        },
        {
            "variable": "DPrime (d') / Beta (β)",
            "definition": "Teoría de Detección de Señales",
            "meaning": (
                "d' mide la capacidad de discriminar estímulos Go vs. 'X' (mayor = "
                "mejor). β mide el sesgo de respuesta (<1 impulsivo; >1 cauteloso)."
            ),
        },
        {
            "variable": "Perseverations",
            "definition": "Respuestas con RT < 100 ms",
            "meaning": (
                "Respuestas anticipatorias o repetitivas demasiado rápidas para ser "
                "reacción consciente al estímulo actual."
            ),
        },
        {
            "variable": "HitRTBlock / HitRTIsi",
            "definition": "Pendientes lineales por bloque e ISI",
            "meaning": (
                "Ritmo de cambio en el tiempo de reacción conforme avanzan los "
                "bloques (vigilancia) o cambia el intervalo entre letras (1s, 2s, 4s)."
            ),
        },
    ]


def build_classification_guide() -> list[dict[str, str]]:
    """Devuelve la guía explicativa de clases, probabilidad y niveles orientativos."""
    return [
        {
            "concept": "Clasificación: Perfil Control (Clase 0)",
            "meaning": (
                "El patrón de tiempos de reacción, omisiones y comisiones de la sesión "
                "se asemeja estadísticamente al grupo de referencia sin diagnóstico de "
                "TDAH en el dataset de entrenamiento (HYPERAKTIV)."
            ),
        },
        {
            "concept": "Clasificación: Perfil compatible con TDAH (Clase 1)",
            "meaning": (
                "El patrón de respuesta muestra similitudes con el grupo clínico de "
                "TDAH del dataset (por ejemplo, mayor variabilidad en los tiempos de "
                "reacción, más lapsos de omisión o respuestas impulsivas)."
            ),
        },
        {
            "concept": "Probabilidad de Perfil TDAH (0% – 100%)",
            "meaning": (
                "Indica el puntaje estimado por el ensamble Random Forest (proporción "
                "de árboles que votan por Clase 1 vs. Clase 0). No mide certeza "
                "médica, sino cercanía estadística al patrón de entrenamiento."
            ),
        },
        {
            "concept": "Nivel Orientativo: Bajo (< 35%)",
            "meaning": (
                "Baja presencia de marcadores atencionales o impulsivos en esta sesión."
            ),
        },
        {
            "concept": "Nivel Orientativo: Moderado / Limítrofe (35% – 64.9%)",
            "meaning": (
                "Zona intermedia: algunos indicadores (como variabilidad o fatiga) "
                "se acercan al umbral del modelo sin ser concluyentes."
            ),
        },
        {
            "concept": "Nivel Orientativo: Elevado (≥ 65%)",
            "meaning": (
                "Alta coincidencia con los marcadores del grupo TDAH en el modelo "
                "experimental. Si existen dificultades cotidianas de atención, se "
                "recomienda consultar con un profesional de la salud."
            ),
        },
    ]


def build_reading_interpretations(
    metrics: CPTMetrics,
    classification: ClassificationResult | None = None,
) -> list[dict[str, str]]:
    """Genera interpretaciones personalizadas de las lecturas y gráficas."""
    items: list[dict[str, str]] = []

    if classification is not None:
        items.append(
            {
                "title": "Evaluación del Clasificador (MLS_project)",
                "reading": (
                    f"{classification.predicted_label} · Probabilidad TDAH: "
                    f"{classification.probability_adhd * 100:.1f}% · Nivel: "
                    f"{classification.risk_level}"
                ),
                "meaning": (
                    "El modelo combina tus tasas de omisión, comisión, velocidad "
                    "media, variabilidad (desviación estándar y coeficiente de "
                    "variación) y fatiga entre bloques junto con sexo y grupo etario."
                ),
            }
        )

    # Inatención (Omisiones)
    if metrics.percent_omissions < 5.0:
        om_note = (
            "Tasa baja de omisiones: mantuviste una detección constante de las "
            "letras objetivo durante la prueba."
        )
    elif metrics.percent_omissions < 15.0:
        om_note = (
            "Tasa moderada de omisiones: se observaron algunos lapsos de "
            "inatención o desconexión momentánea."
        )
    else:
        om_note = (
            "Tasa elevada de omisiones: sugiere lapsos frecuentes de atención "
            "sostenida o pérdida de foco."
        )
    items.append(
        {
            "title": "Atención Sostenida (Omisiones)",
            "reading": (
                f"{metrics.raw_omissions} / {metrics.n_go_trials} "
                f"({metrics.percent_omissions:.1f}%)"
            ),
            "meaning": om_note,
        }
    )

    # Impulsividad (Comisiones y Perseveraciones)
    if metrics.percent_commissions < 15.0:
        com_note = (
            "Buen control inhibitorio: lograste frenar la respuesta en la mayoría "
            "de las apariciones de la letra 'X'."
        )
    elif metrics.percent_commissions < 35.0:
        com_note = (
            "Control inhibitorio intermedio: hubo algunas respuestas automáticas "
            "antes de verificar si la letra era 'X'."
        )
    else:
        com_note = (
            "Tasa alta de comisiones: indica tendencia a responder de forma "
            "impulsiva ante estímulos No-Go ('X')."
        )
    items.append(
        {
            "title": "Control Inhibitorio e Impulsividad (Comisiones)",
            "reading": (
                f"{metrics.raw_commissions} / {metrics.n_nogo_trials} "
                f"({metrics.percent_commissions:.1f}%) · Perseveraciones (<100 ms): "
                f"{metrics.raw_perseverations}"
            ),
            "meaning": com_note,
        }
    )

    # Velocidad y consistencia
    items.append(
        {
            "title": "Velocidad y Consistencia (Hit RT / Hit SE / VarSE)",
            "reading": (
                f"Hit RT: {metrics.raw_hit_rt:.1f} ms · "
                f"Hit SE: {metrics.raw_hit_se:.2f} ms · "
                f"VarSE: {metrics.raw_var_se:.2f} ms"
            ),
            "meaning": (
                "Hit RT mide tu velocidad promedio de respuesta válida; Hit SE y VarSE "
                "reflejan qué tan estable fue tu ritmo entre ensayos y sub-bloques "
                "(valores más altos indican mayor fluctuación atencional)."
            ),
        }
    )

    # Gráficas de Bloque e ISI
    if metrics.raw_hit_rt_block > 5.0:
        blk_note = (
            "La gráfica por bloque muestra una pendiente ascendente (enlentecimiento "
            "progresivo), compatible con fatiga cognitiva hacia el final."
        )
    elif metrics.raw_hit_rt_block < -5.0:
        blk_note = (
            "La gráfica por bloque muestra una pendiente descendente: fuiste "
            "acelerando conforme avanzó la prueba (efecto de práctica o adaptación)."
        )
    else:
        blk_note = (
            "La gráfica por bloque se mantuvo estable, sin deterioro marcado "
            "por fatiga."
        )
    items.append(
        {
            "title": "Lectura de Gráficas: Bloques e ISI",
            "reading": (
                f"HitRTBlock: {metrics.raw_hit_rt_block:+.2f} ms/bloque · "
                f"HitRTIsi: {metrics.raw_hit_rt_isi:+.2f} ms/nivel"
            ),
            "meaning": (
                f"{blk_note} La pendiente por ISI muestra cómo cambia tu velocidad "
                "cuando los estímulos aparecen cada 1 s, 2 s o 4 s."
            ),
        }
    )

    # Detectabilidad y Estilo
    style_note = (
        "estilo rápido/arriesgado (tiendes a presionar ante la duda)"
        if metrics.raw_beta < 1.0
        else "estilo cauteloso/conservador (priorizas evitar errores sobre la rapidez)"
    )
    items.append(
        {
            "title": "Discriminación (d') y Estilo de Respuesta (β)",
            "reading": f"d' = {metrics.raw_dprime:.3f} · β = {metrics.raw_beta:.3f}",
            "meaning": (
                f"d' mide qué tan bien distingues las letras Go de la 'X' (mayor "
                f"valor = mejor discriminación). Tu β sugiere un {style_note}."
            ),
        }
    )

    return items


def build_html_report(
    metrics: CPTMetrics,
    classification: ClassificationResult | None,
    figures: list[tuple[str, go.Figure]],
) -> bytes:
    """Construye un reporte HTML autocontenido (100% offline con Plotly.js embebido)."""
    charts_html = []
    for idx, (title, fig) in enumerate(figures):
        include_js: str | bool = True if idx == 0 else False
        fig_div = fig.to_html(
            full_html=False,
            include_plotlyjs=include_js,
            config={"responsive": True},
        )
        charts_html.append(f'<section class="card"><h3>{title}</h3>{fig_div}</section>')

    cls_html = ""
    if classification is not None:
        cls_html = f"""
        <section class="card">
          <h3>Evaluación del Modelo (MLS_project)</h3>
          <div class="grid">
            <div class="kpi">
              <span class="label">Clasificación</span>
              <span class="val">{classification.predicted_label}</span>
            </div>
            <div class="kpi">
              <span class="label">Probabilidad TDAH</span>
              <span class="val">{classification.probability_adhd * 100:.1f}%</span>
            </div>
            <div class="kpi">
              <span class="label">Nivel Orientativo</span>
              <span class="val">{classification.risk_level}</span>
            </div>
          </div>
          <p class="note">
            Referencia: RandomForestClassifier (OOF ROC-AUC = 0.789, Accuracy = 73.2%,
            n = 97 HYPERAKTIV). Salida experimental no diagnóstica.
          </p>
        </section>
        """

    guide_items = "".join(
        f"<li><strong>{g['concept']}:</strong> {g['meaning']}</li>"
        for g in build_classification_guide()
    )
    reading_items = "".join(
        f"""
        <div class="interp-item">
          <strong>{r["title"]}</strong>
          <div class="interp-reading">{r["reading"]}</div>
          <p>{r["meaning"]}</p>
        </div>
        """
        for r in build_reading_interpretations(metrics, classification)
    )
    glossary_rows = "".join(
        f"""
        <tr>
          <td><code>{g["variable"]}</code></td>
          <td>{g["definition"]}</td>
          <td>{g["meaning"]}</td>
        </tr>
        """
        for g in build_variables_glossary()
    )
    interp_html = f"""
    <section class="card">
      <h3>Interpretación de tus Lecturas y Gráficas</h3>
      {reading_items}
    </section>
    <section class="card">
      <h3>¿Qué significa cada clasificación, probabilidad y nivel orientativo?</h3>
      <ul class="guide-list">{guide_items}</ul>
    </section>
    <section class="card">
      <h3>Glosario de Variables y Biomarcadores</h3>
      <table class="glossary-table">
        <thead>
          <tr>
            <th>Variable</th>
            <th>Cálculo / Rango</th>
            <th>¿Qué mide?</th>
          </tr>
        </thead>
        <tbody>{glossary_rows}</tbody>
      </table>
    </section>
    """

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Reporte CPT-II · Participante {metrics.participant_id}</title>
  <style>
    body {{
      margin: 0;
      padding: 20px;
      background: #0e1117;
      color: #f8fafc;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    .wrap {{ max-width: 1080px; margin: 0 auto; }}
    h1 {{ font-size: 24px; margin-bottom: 4px; }}
    .sub {{ color: #94a3b8; font-size: 14px; margin-bottom: 20px; }}
    .card {{
      background: #161b26;
      border: 1px solid #262f40;
      border-radius: 12px;
      padding: 18px;
      margin-bottom: 18px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 12px;
    }}
    .kpi {{
      background: #0e1117;
      border: 1px solid #1e293b;
      border-radius: 8px;
      padding: 12px;
    }}
    .label {{ display: block; font-size: 12px; color: #94a3b8; }}
    .val {{ display: block; font-size: 20px; font-weight: 700; margin-top: 4px; }}
    .note {{ color: #94a3b8; font-size: 12px; margin-top: 12px; }}
    .interp-item {{
      border-left: 3px solid #38bdf8;
      padding: 8px 12px;
      margin-bottom: 12px;
      background: #0e1117;
      border-radius: 6px;
    }}
    .interp-reading {{
      color: #38bdf8;
      font-size: 13px;
      font-weight: 600;
      margin: 4px 0;
    }}
    .interp-item p {{ margin: 4px 0 0 0; font-size: 14px; color: #cbd5e1; }}
    .guide-list {{ padding-left: 18px; margin: 0; }}
    .guide-list li {{ margin-bottom: 8px; font-size: 14px; color: #cbd5e1; }}
    .glossary-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    .glossary-table th, .glossary-table td {{
      text-align: left;
      padding: 8px 10px;
      border-bottom: 1px solid #262f40;
      vertical-align: top;
      color: #cbd5e1;
    }}
    .glossary-table th {{ color: #94a3b8; font-weight: 600; }}
    .glossary-table code {{ color: #38bdf8; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Reporte CPT-II · Participante {metrics.participant_id}</h1>
    <div class="sub">
      Ensayos: {metrics.total_trials} · Duración:
      {metrics.assessment_duration_ms / 1000:.1f} s ·
      Estado: {"Válida" if metrics.is_valid_session else "Inválida"}
    </div>

    <section class="card">
      <h3>Métricas Principales</h3>
      <div class="grid">
        <div class="kpi"><span class="label">Hit RT</span>
          <span class="val">{metrics.raw_hit_rt:.1f} ms</span></div>
        <div class="kpi"><span class="label">Hit SE</span>
          <span class="val">{metrics.raw_hit_se:.2f} ms</span></div>
        <div class="kpi"><span class="label">Omisiones</span>
          <span class="val">{metrics.raw_omissions}
          ({metrics.percent_omissions:.1f}%)</span></div>
        <div class="kpi"><span class="label">Comisiones</span>
          <span class="val">{metrics.raw_commissions}
          ({metrics.percent_commissions:.1f}%)</span></div>
        <div class="kpi"><span class="label">Detectabilidad (d')</span>
          <span class="val">{metrics.raw_dprime:.3f}</span></div>
        <div class="kpi"><span class="label">Estilo (β)</span>
          <span class="val">{metrics.raw_beta:.3f}</span></div>
        <div class="kpi"><span class="label">VarSE</span>
          <span class="val">{metrics.raw_var_se:.2f} ms</span></div>
        <div class="kpi"><span class="label">Perseveraciones</span>
          <span class="val">{metrics.raw_perseverations}</span></div>
      </div>
    </section>

    {cls_html}
    {interp_html}
    {"".join(charts_html)}
  </div>
</body>
</html>
"""
    return html.encode("utf-8")
