FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

COPY requirements.txt requirements-full.txt pyproject.toml README.md LICENSE ./
COPY configs ./configs
COPY sql ./sql
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements-full.txt \
 && pip install --no-cache-dir --no-build-isolation -e .

# Pre-build SQLite warehouse, metrics, SAR packets, figures, and web console for fast cold start
RUN python -m fraudgraph run --config configs/default.yaml

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/health')"

CMD ["sh", "-c", "uvicorn fraudgraph.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
