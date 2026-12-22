FROM python:3.12-slim

LABEL org.opencontainers.image.source="https://github.com/a1252765/CPT_II_project" \
      org.opencontainers.image.description="Implementación propia de Conners' CPT-II en Streamlit con evaluación ML y reportes offline"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_NO_CACHE=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Instalar uv para gestión reproducible de dependencias
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Copiar manifiestos primero para aprovechar la caché de capas
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Copiar código fuente, configuración de Streamlit y modelo entrenado
COPY app.py ./
COPY .streamlit/ ./.streamlit/
COPY pages/ ./pages/
COPY src/ ./src/
COPY models/ ./models/
COPY data/sessions/.gitkeep ./data/sessions/.gitkeep

# Instalar el paquete local y crear usuario no-root (uid 1000)
RUN uv sync --frozen --no-dev && \
    groupadd --gid 1000 appuser && \
    useradd --uid 1000 --gid 1000 --create-home appuser && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
