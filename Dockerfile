# API web del agente de seguro automotor.
#
#   docker build -t agente-seguros .
#   docker run --env-file .env -p 8000:8000 agente-seguros
#
# Las llaves van como variables de entorno al correr el contenedor, nunca en la imagen
# (.dockerignore deja afuera el .env). El índice vectorial (.chroma/) se copia del disco:
# así el contenedor no re-indexa el PDF ni gasta embeddings al arrancar.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1

WORKDIR /app

# Primero solo las dependencias: esta capa se reutiliza mientras no cambie uv.lock.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY . .
RUN uv sync --frozen --no-dev && uv run --no-sync scripts/simular_polizas.py

EXPOSE 8000
# Las plataformas (Render, Railway, Fly) avisan el puerto en $PORT.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/health')"
CMD ["sh", "-c", "uv run --no-sync uvicorn --factory api.app:crear_app --host 0.0.0.0 --port ${PORT:-8000}"]
