FROM python:3.12-slim

ARG UID=1000
ARG GID=1000

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODELS_DIR=/models

WORKDIR /app

# Create non-root user matching typical Linux host UID/GID for bind-mounted model files
RUN groupadd -g ${GID} appuser && \
    useradd -m -u ${UID} -g ${GID} appuser && \
    mkdir -p /models /app && \
    chown -R appuser:appuser /models /app

COPY requirements.txt .
RUN pip install --no-cache-dir --default-timeout=120 --retries 5 -r requirements.txt

COPY parsers ./parsers
COPY scripts ./scripts
COPY diff_engine.py graph_builder.py neuron_graph.py server.py ./
RUN chown -R appuser:appuser /app

USER appuser

EXPOSE 8010

HEALTHCHECK --interval=15s --timeout=4s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8010/api/health', timeout=3)" || exit 1

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8010", "--workers", "1"]
