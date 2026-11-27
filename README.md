# CPT-II · Implementación Propia en Streamlit

Implementación interactiva de la prueba neuropsicológica **Conners' Continuous Performance Test II (CPT-II)** en Python + Streamlit, diseñada como proyecto alterno a `ARC_project`.

## Características principales

- **Protocolo estándar CPT-II (`full`):** 6 bloques × 3 sub-bloques × 20 ensayos (**360 ensayos**, ~14 min), duración de estímulo `250 ms`, ISIs de `1 s`, `2 s` y `4 s` permutados por bloque, y proporción `90% Go` (letras distintas de `X`) / `10% No-Go` (`X`).
- **Modo Demo rápida (`demo`):** 2 bloques × 3 sub-bloques × 10 ensayos (**60 ensayos**, ~2.3 min) conservando los 3 ISIs y el ratio 90/10, además de un botón para **simular una sesión** y explorar el dashboard al instante.
- **Captura de tiempos de reacción en milisegundos:** Componente bidireccional HTML/JS (`performance.now()` + `requestAnimationFrame`) embebido en Streamlit que registra barra espaciadora o clic/toque sin latencia de red.
- **Motor de métricas crudas (`src/cpt_ii/scoring.py`):**
  - `Raw Score Omissions` y `%`
  - `Raw Score Commissions` y `%`
  - `Raw Score Perseverations` (`RT < 100 ms`) y `%`
  - `Raw Score HitRT`, `Raw Score HitSE`, `Raw Score VarSE`
  - Teoría de Detección de Señales: `Raw Score DPrime` ($d'$) y `Raw Score Beta` ($\beta$)
  - Pendientes de vigilancia y ritmo: `HitRTBlock`, `HitSEBlock`, `HitRTIsi`, `HitSEIsi`
  - Regla de validez clínica equivalente a `Raw Score Omissions < 300` (en 360 ensayos).
- **Dashboard interactivo y QR portable:** Gráficas con Plotly de RT por bloque, RT por ISI, histograma y serie temporal; código **QR** para abrir resultados y gráficas en el celular dentro de la red local y descarga de reporte HTML autocontenido.
- **Privacidad, IDs sin colisiones y persistencia en MongoDB:**
  - **Aviso de privacidad y consentimiento** obligatorio antes de iniciar la prueba.
  - **ID único autogenerado** (`CPT-YYMMDDHHMMSS-XXXXXX`) por sesión para evitar colisiones cuando varios usuarios realizan la prueba en paralelo en la misma red local.
  - **Persistencia en MongoDB** (`MONGO_URI`, `MONGO_DB`) con respaldo automático local en `data/sessions/`.
- **Exportación compatible con `ARC_project`:** CSV delimitado por `;` y codificación `utf-8-sig` con columnas `Trial1..Trial360`, `Response1..Response360` y `Raw Score ...`.

## Ejecución local con `uv`

```bash
uv sync
uv run streamlit run app.py
```

## Ejecución portable con Docker

```bash
docker compose up --build
```

Luego abre `http://localhost:8501` en tu navegador. Las sesiones guardadas se persisten en `./data/sessions/`.

## Pruebas y calidad de código

```bash
uv run pytest
uv run ruff check src tests app.py
```

> **Nota:** Esta herramienta tiene fines académicos y experimentales. Calcula métricas crudas y no incluye baremos normativos comerciales ($T$-scores), por lo que no sustituye una evaluación clínica profesional.
