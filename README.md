# CPT-II · Implementación Propia en Streamlit

Implementación interactiva de la prueba neuropsicológica **Conners' Continuous Performance Test II (CPT-II)** en Python + Streamlit, lista para descargarse y ejecutarse como contenedor Docker en **Windows, macOS (Intel y Apple Silicon) y Linux** sin instalar Python ni dependencias locales.

---

## Ejecución rápida en cualquier computadora (1 solo comando)

Solo necesitas tener instalado **Docker** (Docker Desktop en Windows/macOS, o Docker/Podman en Linux). No necesitas clonar este repositorio.

```bash
docker run --rm -p 8501:8501 ghcr.io/a1252765/cpt_ii_project:latest
```

Luego abre tu navegador en: **http://localhost:8501**

### Opciones útiles al ejecutar el contenedor

- **Guardar las sesiones en tu computadora** (para no perderlas al cerrar el contenedor):
  ```bash
  docker run --rm -p 8501:8501 \
    -v "$(pwd)/cpt_sessions:/app/data/sessions" \
    ghcr.io/a1252765/cpt_ii_project:latest
  ```
  *(En PowerShell de Windows usa `${PWD}/cpt_sessions:/app/data/sessions`).*

- **Habilitar la página privada de Estadísticas Globales** (definiendo tu contraseña de administrador):
  ```bash
  docker run --rm -p 8501:8501 \
    -e CPT_ADMIN_PASSWORD="tu-clave-segura" \
    -v "$(pwd)/cpt_sessions:/app/data/sessions" \
    ghcr.io/a1252765/cpt_ii_project:latest
  ```

- **Compartir resultados por QR en tu red Wi-Fi local:** si deseas que otra persona escanee el código QR desde su celular en la misma red, pasa la IP local de tu computadora con `CPT_PUBLIC_URL` (o edítala directamente en el campo *URL base para el QR* del dashboard):
  ```bash
  docker run --rm -p 8501:8501 \
    -e CPT_PUBLIC_URL="http://192.168.1.50:8501" \
    ghcr.io/a1252765/cpt_ii_project:latest
  ```

---

## Ejecución completa con MongoDB (`docker compose`)

Si prefieres persistir las sesiones en **MongoDB 7** además del respaldo local en `data/sessions/`:

```bash
git clone https://github.com/a1252765/CPT_II_project.git
cd CPT_II_project
cp .env.example .env
# Edita .env para definir CPT_ADMIN_PASSWORD
docker compose up -d
```

Para construir la imagen localmente en lugar de descargarla de GHCR:

```bash
docker compose up --build -d
```

---

## Características principales

- **Protocolo estándar CPT-II (`full`):** 6 bloques × 3 sub-bloques × 20 ensayos (**360 ensayos**, ~14 min), duración de estímulo `250 ms`, ISIs de `1 s`, `2 s` y `4 s` permutados por bloque, y proporción `90% Go` (letras distintas de `X`) / `10% No-Go` (`X`).
- **Modo Demo rápida (`demo`):** 2 bloques × 3 sub-bloques × 10 ensayos (**60 ensayos**, ~2.3 min) conservando los 3 ISIs y el ratio 90/10, además de un botón para **simular una sesión** en memoria (nunca se almacena en disco ni en BD).
- **Captura de tiempos de reacción en milisegundos:** Componente bidireccional HTML/JS (`performance.now()` + `requestAnimationFrame`) embebido en Streamlit que registra barra espaciadora o clic/toque sin latencia de red.
- **Aviso de privacidad y encuesta previa:** Consentimiento informado, generación automática de ID único sin colisiones (`CPT-YYMMDDHHMMSS-XXXXXX`) y encuesta previa (edad, sexo, diagnóstico previo de TDAH, uso de medicación y nombre/correo opcional).
- **Motor de métricas crudas (`src/cpt_ii/scoring.py`):**
  - `Raw Score Omissions`, `Raw Score Commissions`, `Raw Score Perseverations` (`RT < 100 ms`), `Raw Score HitRT`, `Raw Score HitSE`, `Raw Score VarSE`, `Raw Score DPrime` ($d'$), `Raw Score Beta` ($\beta$), y pendientes `HitRTBlock`, `HitSEBlock`, `HitRTIsi`, `HitSEIsi`.
  - Regla de validez clínica equivalente a `Raw Score Omissions < 300` (en 360 ensayos).
- **Evaluación experimental con modelo ML (`MLS_project`):** Integra el `RandomForestClassifier` entrenado sobre HYPERAKTIV (`OOF ROC-AUC = 0.789`, `Accuracy = 73.2%`), mostrando clasificación, probabilidad, nivel orientativo e importancia de biomarcadores.
- **Dashboard interactivo, interpretación y exportación offline:**
  - Gráficas interactivas en Plotly, interpretación personalizada de lecturas y glosario completo de variables (`hit_rt_cv`, `fatigue_rt_diff`, `d'`, `β`, etc.).
  - **Reporte HTML 100% autocontenido (funciona sin internet)** con Plotly.js incrustado, código **QR** de acceso en red local, diccionario de variables (CSV) y CSV compatible con `ARC_project` (`;` / `utf-8-sig`).
- **Página privada de Estadísticas Globales (`pages/1_Estadisticas_Globales.py`):** Protegida mediante `CPT_ADMIN_PASSWORD`, con análisis agregado de la cohorte, descarga consolidada y eliminación de registros.

---

## Ejecución y desarrollo local con `uv`

```bash
uv sync
cp .env.example .env
uv run streamlit run app.py
```

### Pruebas y calidad de código

```bash
uv run ruff check src pages tests app.py
uv run pytest -v
```

> **Nota:** Esta herramienta tiene fines estrictamente académicos y experimentales. Calcula métricas crudas y una estimación estadística de referencia (`MLS_project`); no incluye baremos normativos comerciales ($T$-scores) ni sustituye una evaluación clínica profesional.
