FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_JSON=/app/model.json \
    MODEL_NPZ=/app/weights.npz \
    SERVING_HOST=0.0.0.0 \
    SERVING_PORT=8000 \
    GRPC_HOST=0.0.0.0 \
    GRPC_PORT=50051 \
    GRPC_MAX_WORKERS=4 \
    RUNS_DIR=/app/runs/phase4_dashboard_demo \
    DASHBOARD_HOST=0.0.0.0 \
    DASHBOARD_PORT=8010

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends bash \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY . /app

EXPOSE 8000 8010 50051

CMD ["bash", "scripts/start_dashboard.sh"]
